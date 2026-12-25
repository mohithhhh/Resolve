import type { Rating } from '../lib/types'

const OPTIONS: { score: Rating; label: string; icon: string }[] = [
  {
    score: 1,
    label: 'Helpful',
    icon: 'M7 10v11M15 5.9 14 10h5.8a2 2 0 0 1 2 2.3l-1.4 7A2 2 0 0 1 18.4 21H7V10l4-8a3 3 0 0 1 4 3.9Z',
  },
  {
    score: -1,
    label: 'Not helpful',
    icon: 'M17 14V3M9 18.1 10 14H4.2a2 2 0 0 1-2-2.3l1.4-7A2 2 0 0 1 5.6 3H17v11l-4 8a3 3 0 0 1-4-3.9Z',
  },
]

/** Thumbs up and down under an answer. The chosen one stays highlighted. */
export function FeedbackButtons({
  value,
  onRate,
}: {
  value: Rating | null | undefined
  onRate: (score: Rating) => void
}) {
  return (
    <div className="mt-1 flex gap-1 pl-1" role="group" aria-label="Rate this answer">
      {OPTIONS.map(({ score, label, icon }) => {
        const chosen = value === score
        return (
          <button
            key={score}
            type="button"
            title={label}
            aria-label={label}
            aria-pressed={chosen}
            onClick={() => onRate(score)}
            className={`rounded-md p-1 hover:bg-slate-100 ${
              chosen ? 'text-indigo-600' : 'text-slate-400 hover:text-slate-600'
            }`}
          >
            <svg
              viewBox="0 0 24 24"
              className="h-4 w-4"
              fill={chosen ? 'currentColor' : 'none'}
              fillOpacity={chosen ? 0.15 : 0}
              stroke="currentColor"
              strokeWidth={2}
              strokeLinecap="round"
              strokeLinejoin="round"
              aria-hidden="true"
            >
              <path d={icon} />
            </svg>
          </button>
        )
      })}
    </div>
  )
}
