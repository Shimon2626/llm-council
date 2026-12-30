// Saved picker choices -> current model versions (OpenRouter catalog, 2026-12-30).
const UPGRADES = {
  'anthropic/claude-opus-5.5': 'anthropic/claude-opus-5.6',
  'anthropic/claude-sonnet-5.5': 'anthropic/claude-sonnet-5.6',
  'anthropic/claude-fable-5.1': 'anthropic/claude-fable-5.2',
  'openai/gpt-6.1-sol': 'openai/gpt-6.2-sol',
  'openai/gpt-6.1-sol-pro': 'openai/gpt-6.2-sol-pro',
  'moonshotai/kimi-k3': 'moonshotai/kimi-k3.1-pro',
  'z-ai/glm-5.3': 'z-ai/glm-5.4',
  'deepseek/deepseek-v4.1-flash': 'deepseek/deepseek-v4.1-flash-1214',
  'thinkingmachines/inkling:free': null, // no longer on OpenRouter
  'poolside/laguna-s-2.1:free': null, // no longer on OpenRouter
};

// Returns the seat on its current version, or null if the model is gone.
export function upgradeSeat(seat) {
  if (!seat || seat.provider !== 'openrouter' || !(seat.model in UPGRADES)) return seat;
  const model = UPGRADES[seat.model];
  return model ? { ...seat, model } : null;
}

export function upgradeSeats(seats) {
  const byKey = new Map();
  for (const seat of seats.map(upgradeSeat)) {
    if (seat) byKey.set(`${seat.provider}:${seat.model}`, seat);
  }
  return [...byKey.values()];
}
