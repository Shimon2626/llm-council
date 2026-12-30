// Markdown exports embed pictures as base64 text, which models cannot read.
export function stripImageData(text) {
  return text.replace(/data:image\/[\w.+-]+;base64,[A-Za-z0-9+/=]+/g, '[embedded image removed]');
}
