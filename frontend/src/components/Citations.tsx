import type { Source } from '../lib/types'

/** An answer's text, with "[1]" markers shown as small badges. */
export function CitedText({ text }: { text: string }) {
  const parts = text.split(/(\[\d+\])/g).map((part, index) => {
    const match = /^\[(\d+)\]$/.exec(part)
    if (!match) return part
    return (
      <sup
        key={index}
        className="mx-0.5 rounded bg-indigo-100 px-1 text-[10px] font-semibold text-indigo-700"
      >
        {match[1]}
      </sup>
    )
  })
  return <>{parts}</>
}

export function SourceList({ sources }: { sources: Source[] }) {
  return (
    <div className="mt-2 border-t border-slate-100 pt-2">
      <p className="mb-1 text-[11px] font-medium uppercase tracking-wide text-slate-400">Sources</p>
      <ol className="space-y-0.5 text-xs text-slate-600">
        {sources.map((s) => (
          <li key={s.number} className="flex gap-1.5">
            <span className="font-semibold text-indigo-700">{s.number}</span>
            <span>
              {s.title}
              {s.section && <span className="text-slate-400"> › {s.section}</span>}
            </span>
          </li>
        ))}
      </ol>
    </div>
  )
}
