// A network chunk can end anywhere, including inside an event or a multi-byte
// character, so only complete lines are parsed and the rest is carried over.
export async function readSSE(reader, onEvent) {
  const decoder = new TextDecoder();
  let buffer = '';
  let finished = false;

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;

    buffer += decoder.decode(value, { stream: true });
    const lines = buffer.split('\n');
    buffer = lines.pop();

    for (const line of lines) {
      if (!line.startsWith('data: ')) continue;
      try {
        const event = JSON.parse(line.slice(6));
        finished ||= event.type === 'complete' || event.type === 'error';
        onEvent(event.type, event);
      } catch (e) {
        console.error('Failed to parse SSE event:', e);
      }
    }
  }

  if (!finished) {
    onEvent('error', {
      type: 'error',
      message: 'The connection closed before the run finished. Reload to see whether it was saved.',
    });
  }
}
