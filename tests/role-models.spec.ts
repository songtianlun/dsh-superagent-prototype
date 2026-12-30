import { afterEach, expect, it, vi } from 'vitest'
import { Context } from '@deepseek-ai/cordis'
import { AgentModel, modelSelectionProjectionDefinition, type Agent, type ModelSelection, type ModelSelectionProjectionState } from '@deepseek-ai/dsh-agent'
import { SessionId, type Session, type SessionEvent, type SessionHeader, type SessionLogOffset } from '@deepseek-ai/dsh-session'
import { ReasoningEffortId } from '@deepseek-ai/dsh-llm'
import { initializeRoleModel } from '../src/app/role-models.ts'
const contexts: Context[] = []
afterEach(async () => { await Promise.all(contexts.splice(0).map(ctx => ctx.fiber.dispose())); vi.restoreAllMocks() })
async function fixture() {
  const ctx = new Context(); contexts.push(ctx)
  const resolve = vi.fn(async value => value)
  const flush = vi.fn(async () => {})
  ctx.reflect.provide('llm', { resolveCallConfig: resolve })
  ctx.reflect.provide('sessionPersistence', { flush })
  const events: SessionEvent[] = []
  let projection: ModelSelectionProjectionState = modelSelectionProjectionDefinition.init({} as SessionHeader, 0 as SessionLogOffset)
  let lastHeader: ReturnType<Session['requestHeader']>
  const session = {
    id: SessionId('role-model'),
    requestHeader: () => lastHeader,
    snapshotEvents: () => [...events],
    append: (type: string, data: unknown) => {
      const event = { seq: events.length, time: Date.now(), type, data } as SessionEvent
      events.push(event)
      if (type === 'request/header') lastHeader = (data as { header: ReturnType<Session['requestHeader']> }).header
      projection = modelSelectionProjectionDefinition.apply(projection, event)
      ctx.emit('session/event', session, event)
      return event
    },
  } as unknown as Session
  const hostDefaults = { provider: 'host', model: 'default', reasoningEffort: ReasoningEffortId('high') }
  const model = new AgentModel(() => projection, session, hostDefaults)
  const agent = { ctx, session, model } as unknown as Agent
  const record = (selection: ModelSelection) => { session.append('request/header', { header: { config: selection }, reason: 'initial' }) }
  return { ctx, agent, resolve, flush, record, hostDefaults }
}
it('keeps initial routing on the role model without saving the host default', async () => {
  const { ctx, agent, record, flush, hostDefaults } = await fixture()
  await initializeRoleModel(ctx, agent, { provider: 'worker-provider', model: 'worker-model' })
  const selected = agent.model.current()
  expect(selected).toEqual({ provider: 'worker-provider', model: 'worker-model' })
  expect(hostDefaults).toEqual({ provider: 'host', model: 'default', reasoningEffort: ReasoningEffortId('high') })
  expect(agent.session.snapshotEvents().some(event => event.type === 'model/selection')).toBe(true)
  expect(flush).toHaveBeenCalledOnce()
  record(selected!)
  // Later steps and retries stay on the recorded role model.
  expect(agent.model.current()).toEqual(selected)
})
it('lets a later explicit selection win over the initialized role model', async () => {
  const { ctx, agent } = await fixture()
  await initializeRoleModel(ctx, agent, { provider: 'worker', model: 'one' })
  const inFlight = agent.model.current()
  const manual = { provider: 'manual', model: 'two', reasoningEffort: ReasoningEffortId('low') }
  agent.model.select(manual)
  expect(inFlight).toEqual({ provider: 'worker', model: 'one' })
  expect(agent.model.current()).toEqual(manual)
})
it.each(['header', 'selection'])('preserves a resumed Session with existing %s', async kind => {
  const { ctx, agent, resolve } = await fixture()
  const existing = { provider: 'existing', model: 'keep' }
  if (kind === 'header') agent.session.append('request/header', { header: { config: existing }, reason: 'initial' })
  else agent.session.append('model/selection', existing)
  await initializeRoleModel(ctx, agent, { provider: 'worker', model: 'new' })
  expect(resolve).not.toHaveBeenCalled()
  expect(agent.model.current()).toEqual(existing)
})
it('inherits the host when unset and fails unavailable routes before recording a selection', async () => {
  const { ctx, agent, resolve } = await fixture()
  await initializeRoleModel(ctx, agent, null)
  expect(agent.model.current()).toMatchObject({ provider: 'host', model: 'default' })
  resolve.mockRejectedValueOnce(new Error('unknown provider'))
  await expect(initializeRoleModel(ctx, agent, { provider: 'unknown', model: 'x' })).rejects.toThrow('unknown provider')
  expect(agent.session.snapshotEvents().some(event => event.type === 'model/selection')).toBe(false)
})
