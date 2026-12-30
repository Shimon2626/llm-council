// Every typed word must appear in "provider/model", in any order.
export function matchesSearch(provider, model, query) {
  const text = `${provider}/${model}`.toLowerCase();
  return query.toLowerCase().split(/\s+/).every((word) => text.includes(word));
}
