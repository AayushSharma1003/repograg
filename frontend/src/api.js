async function json(resp) {
  if (!resp.ok) {
    const body = await resp.text()
    throw new Error(`${resp.status}: ${body}`)
  }
  return resp.json()
}

export const api = {
  repos: () => fetch('/api/repos').then(json),
  files: (repo) => fetch(`/api/files?repo=${encodeURIComponent(repo)}`).then(json),
  file: (repo, path) =>
    fetch(`/api/file?repo=${encodeURIComponent(repo)}&path=${encodeURIComponent(path)}`).then(json),
  query: (repo, query, k = 5) =>
    fetch('/api/query', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ repo, query, k }),
    }).then(json),
  indexFromUrl: (url) =>
    fetch('/api/repos/from-url', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ url }),
    }).then(json),
  indexJob: (jobId) => fetch(`/api/repos/from-url/${encodeURIComponent(jobId)}`).then(json),
  graph: (repo, file = null) =>
    fetch(
      `/api/graph?repo=${encodeURIComponent(repo)}` +
        (file ? `&file=${encodeURIComponent(file)}` : ''),
    ).then(json),
}
