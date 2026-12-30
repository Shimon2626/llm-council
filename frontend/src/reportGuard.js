// An earlier council report holds only previews of its files, so it is easy to
// attach it by mistake in place of the document it is named after.
export function attachedReports(attachments) {
  return attachments.filter((a) => a.content?.includes('# LLM Council Report')).map((a) => a.name);
}
