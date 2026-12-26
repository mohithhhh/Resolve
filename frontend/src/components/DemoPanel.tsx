import type { DemoInfo } from '../lib/api'

/** Shown on an empty conversation in demo mode: customers to play and things to try. */
export function DemoPanel({ demo, onTry }: { demo: DemoInfo; onTry: (text: string) => void }) {
  return (
    <div className="m-auto w-full max-w-2xl py-4">
      <p className="mb-1 text-center text-sm font-medium text-slate-800">
        Try Resolve as one of Northwind Cloud&apos;s customers
      </p>
      <p className="mb-4 text-center text-xs text-slate-500">
        Everyone here is made up. Refunds over $50 wait in the{' '}
        <a href="#/admin" className="text-indigo-600 hover:underline">
          approval queue
        </a>
        , where you can approve them yourself.
      </p>
      <div className="grid gap-2 sm:grid-cols-2">
        {demo.personas.map((p) => (
          <div key={p.email} className="rounded-xl bg-white p-3 ring-1 ring-slate-200">
            <p className="text-sm font-medium text-slate-900">{p.name}</p>
            <p className="text-xs text-slate-500">
              {p.email} · {p.plan}
            </p>
            <p className="mt-1 text-xs text-slate-600">{p.story}</p>
            <div className="mt-2 flex flex-col gap-1">
              {p.tries.map((t) => (
                <button
                  key={t}
                  onClick={() => onTry(t)}
                  className="rounded-lg bg-slate-50 px-2 py-1 text-left text-xs text-slate-700 ring-1 ring-slate-200 hover:ring-indigo-400"
                >
                  {t}
                </button>
              ))}
            </div>
          </div>
        ))}
      </div>
      {demo.also_try.length > 0 && (
        <>
          <p className="mt-4 mb-2 text-center text-xs text-slate-500">
            Or test the guardrails and escalation:
          </p>
          <div className="flex flex-wrap justify-center gap-2">
            {demo.also_try.map((t) => (
              <button
                key={t}
                onClick={() => onTry(t)}
                className="rounded-full bg-white px-3 py-1.5 text-xs text-slate-700 ring-1 ring-slate-200 hover:ring-indigo-400"
              >
                {t}
              </button>
            ))}
          </div>
        </>
      )}
    </div>
  )
}
