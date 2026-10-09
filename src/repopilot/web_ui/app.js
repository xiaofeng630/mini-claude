const get = (id) => document.getElementById(id)
let currentId = null
let renderedEvents = 0
let busy = false
let activeRun = false
let currentState = null

function updateResumeMode() {
  const resuming = Boolean(get('resume').value.trim())
  get('task').disabled = resuming
  get('task').required = !resuming
  get('verify').disabled = resuming
  get('commit').disabled = resuming
  get('start-button').textContent = resuming ? '▶ 继续任务' : '▶ 开始任务'
}

async function request(path, options = {}) {
  const response = await fetch(path, { ...options, headers: { 'Content-Type': 'application/json' } })
  const body = await response.json()
  if (!response.ok) throw new Error(body.detail || `HTTP ${response.status}`)
  return body
}

function showError(error) {
  get('error').textContent = String(error)
  get('error').classList.remove('hidden')
}

function text(tag, value, className = '') {
  const element = document.createElement(tag)
  element.textContent = value
  element.className = className
  return element
}

function renderEvent(event) {
  const card = document.createElement('article')
  card.className = `event event-${event.type}`
  const title = event.type === 'command' ? `STEP ${event.step} · 待执行命令`
    : event.type === 'observation' ? `STEP ${event.step} · 执行结果 ${event.returncode === 0 ? '✓' : `(${event.returncode})`}`
    : event.type === 'verification' ? `STEP ${event.step} · 独立验证 ${event.returncode === 0 ? '✓' : `(${event.returncode})`}`
    : `STEP ${event.step} · 模型响应问题`
  card.append(text('div', title, 'event-label'))
  const content = event.command || event.output || event.message || '(没有输出)'
  card.append(text('pre', content, event.type === 'command' ? 'event-command' : 'event-output'))
  get('timeline').append(card)
}

function render(state) {
  currentState = state
  currentId = state.id
  const active = ['running', 'waiting_approval', 'stopping'].includes(state.status)
  activeRun = active
  const labels = { running: '运行中', waiting_approval: '等待批准', stopping: '正在停止', submitted: '已完成', step_limit: '达到步数上限', cancelled: '已停止', error: '运行错误' }
  get('status').textContent = labels[state.status] || state.status
  get('status').className = `status-${state.status}`
  get('steps').textContent = String(state.result?.steps ?? state.steps ?? state.events.filter((event) => event.type === 'command').length)
  get('verification').textContent = state.result?.verification ? (state.result.verification.returncode === 0 ? '通过' : '失败') : '—'
  get('start-button').disabled = active || busy
  get('cancel-button').classList.toggle('hidden', !active || state.status === 'stopping')
  get('approval').classList.toggle('hidden', !state.pending)
  if (state.pending) get('pending-command').textContent = state.pending
  if (renderedEvents > state.events.length) { get('timeline').replaceChildren(); renderedEvents = 0 }
  if (renderedEvents === 0 && state.events.length) get('timeline').replaceChildren()
  state.events.slice(renderedEvents).forEach(renderEvent)
  renderedEvents = state.events.length
  if (state.result) {
    get('result-card').classList.remove('hidden')
    get('resume-current').classList.toggle('hidden', !['error', 'step_limit'].includes(state.status))
    get('summary').textContent = state.result.summary || '没有生成总结。'
    const parts = [state.result.git_status === '' ? 'Git 工作区：干净' : state.result.git_status ? `Git 状态：${state.result.git_status.trim()}` : '']
    if (state.result.commit_hash) parts.push(`提交：${state.result.commit_hash.slice(0, 12)}`)
    get('result-meta').textContent = parts.filter(Boolean).join(' · ')
    get('patch').textContent = state.result.patch || '(没有 Git 变更)'
    get('output-path').textContent = `运行记录：${state.output}`
  }
}

async function refresh() {
  if (!currentId) {
    const state = await request('/api/runs/current')
    if (state) render(state)
    return
  }
  render(await request(`/api/runs/${currentId}`))
}

get('run-form').addEventListener('submit', async (event) => {
  event.preventDefault()
  busy = true
  get('error').classList.add('hidden')
  get('start-button').disabled = true
  try {
    const resuming = Boolean(get('resume').value.trim())
    const state = await request('/api/runs', { method: 'POST', body: JSON.stringify({
      repo: get('repo').value.trim(), task: resuming ? '' : get('task').value.trim(),
      resume: resuming ? get('resume').value.trim() : null,
      model: get('model').value.trim(), api_base: get('api-base').value.trim(),
      api_key: get('api-key').value, step_limit: Number(get('step-limit').value),
      verify: resuming ? null : get('verify').value.trim() || null,
      commit: resuming ? null : get('commit').value.trim() || null,
    }) })
    get('api-key').value = ''
    get('result-card').classList.add('hidden')
    get('timeline').replaceChildren()
    renderedEvents = 0
    render(state)
  } catch (error) { showError(error) }
  finally { busy = false; get('start-button').disabled = activeRun }
})

get('resume').addEventListener('input', updateResumeMode)
get('resume-current').addEventListener('click', () => {
  if (!currentState) return
  get('repo').value = currentState.repo
  get('resume').value = currentState.output
  updateResumeMode()
  get('api-key').focus()
  get('run-form').scrollIntoView({ behavior: 'smooth' })
})

async function decide(approve) {
  if (!currentId) return
  try {
    render(await request(`/api/runs/${currentId}/decision`, { method: 'POST', body: JSON.stringify({
      approve, reason: get('reject-reason').value,
    }) }))
    get('reject-reason').value = ''
  } catch (error) { showError(error) }
}

get('approve-button').addEventListener('click', () => decide(true))
get('reject-button').addEventListener('click', () => decide(false))
get('cancel-button').addEventListener('click', async () => {
  if (!currentId) return
  try { render(await request(`/api/runs/${currentId}/cancel`, { method: 'POST' })) }
  catch (error) { showError(error) }
})

refresh().catch(showError)
setInterval(() => { if (activeRun) refresh().catch(showError) }, 800)
