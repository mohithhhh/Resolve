import { useState } from 'react'

// Categorical slots 1 and 2 of the validated default palette (light surface).
const SERIES = ['#257de0', '#f47230'] as const

const WIDTH = 560
const HEIGHT = 180
const PAD = { top: 12, right: 44, bottom: 24, left: 44 }
const PLOT_W = WIDTH - PAD.left - PAD.right
const PLOT_H = HEIGHT - PAD.top - PAD.bottom

function niceMax(value: number): number {
  if (value <= 0) return 1
  const exp = 10 ** Math.floor(Math.log10(value))
  const step = [1, 2, 2.5, 5, 10].find((s) => s * exp >= value) ?? 10
  return step * exp
}

/** A bar with a 4px rounded top, anchored square to the baseline. */
function roundedBar(x: number, y: number, w: number, h: number): string {
  const r = Math.min(4, w / 2, h)
  return `M${x},${y + h} V${y + r} Q${x},${y} ${x + r},${y} H${x + w - r} Q${x + w},${y} ${x + w},${y + r} V${y + h} Z`
}

function shortDate(date: string): string {
  return new Date(`${date}T00:00:00Z`).toLocaleDateString(undefined, {
    month: 'short',
    day: 'numeric',
    timeZone: 'UTC',
  })
}

function Axis({ max, format }: { max: number; format: (v: number) => string }) {
  return (
    <g className="text-[10px]" fill="#666666">
      {[0, 0.5, 1].map((f) => {
        const y = PAD.top + PLOT_H * (1 - f)
        return (
          <g key={f}>
            <line x1={PAD.left} x2={WIDTH - PAD.right} y1={y} y2={y} stroke="#e2e8f0" />
            <text x={PAD.left - 6} y={y + 3} textAnchor="end">
              {format(max * f)}
            </text>
          </g>
        )
      })}
    </g>
  )
}

function Tooltip({ x, y, lines }: { x: number; y: number; lines: string[] }) {
  const left = Math.min(Math.max(x, 70), WIDTH - 70)
  return (
    <div
      className="pointer-events-none absolute -translate-x-1/2 -translate-y-full rounded-md bg-slate-900 px-2 py-1 text-xs whitespace-nowrap text-white shadow"
      style={{ left: `${(left / WIDTH) * 100}%`, top: `${(Math.max(y, 30) / HEIGHT) * 100}%` }}
    >
      {lines.map((l) => (
        <div key={l}>{l}</div>
      ))}
    </div>
  )
}

/** One series of daily values as bars, with a tooltip per bar. */
export function DailyBars({
  label,
  points,
  format,
}: {
  label: string
  points: { date: string; value: number }[]
  format: (v: number) => string
}) {
  const [hover, setHover] = useState<number | null>(null)
  const max = niceMax(Math.max(0, ...points.map((p) => p.value)))
  const slot = PLOT_W / Math.max(points.length, 1)
  const barW = Math.max(Math.min(slot - 2, 28), 2)
  return (
    <div className="relative">
      <svg viewBox={`0 0 ${WIDTH} ${HEIGHT}`} className="w-full" role="img" aria-label={label}>
        <Axis max={max} format={format} />
        {points.map((p, i) => {
          const h = (p.value / max) * PLOT_H
          const x = PAD.left + slot * i + (slot - barW) / 2
          const y = PAD.top + PLOT_H - h
          return (
            <g key={p.date} onMouseEnter={() => setHover(i)} onMouseLeave={() => setHover(null)}>
              <rect
                x={PAD.left + slot * i}
                y={PAD.top}
                width={slot}
                height={PLOT_H}
                fill="transparent"
              />
              {h > 0 && (
                <path
                  d={roundedBar(x, y, barW, h)}
                  fill={SERIES[0]}
                  opacity={hover === null || hover === i ? 1 : 0.5}
                />
              )}
              {(i === 0 || i === points.length - 1 || points.length <= 8) && (
                <text
                  x={PAD.left + slot * i + slot / 2}
                  y={HEIGHT - 6}
                  textAnchor="middle"
                  className="text-[10px]"
                  fill="#666666"
                >
                  {shortDate(p.date)}
                </text>
              )}
            </g>
          )
        })}
      </svg>
      {hover !== null && points[hover] && (
        <Tooltip
          x={PAD.left + slot * hover + slot / 2}
          y={PAD.top + PLOT_H - (points[hover].value / max) * PLOT_H - 6}
          lines={[shortDate(points[hover].date), `${label}: ${format(points[hover].value)}`]}
        />
      )}
    </div>
  )
}

/** Up to two daily series as lines, named at their ends, with a crosshair tooltip. */
export function DailyLines({
  series,
  dates,
  format,
}: {
  series: { name: string; values: (number | null)[] }[]
  dates: string[]
  format: (v: number) => string
}) {
  const [hover, setHover] = useState<number | null>(null)
  const all = series.flatMap((s) => s.values.filter((v): v is number => v !== null))
  const max = niceMax(Math.max(0, ...all))
  const step = dates.length > 1 ? PLOT_W / (dates.length - 1) : 0
  const xAt = (i: number) => PAD.left + (dates.length > 1 ? step * i : PLOT_W / 2)
  const yAt = (v: number) => PAD.top + PLOT_H * (1 - v / max)
  return (
    <div className="relative">
      <div className="mb-1 flex gap-3 text-xs text-slate-600">
        {series.map((s, k) => (
          <span key={s.name} className="flex items-center gap-1">
            <span className="h-0.5 w-3 rounded" style={{ background: SERIES[k] }} />
            {s.name}
          </span>
        ))}
      </div>
      <svg
        viewBox={`0 0 ${WIDTH} ${HEIGHT}`}
        className="w-full"
        role="img"
        aria-label={series.map((s) => s.name).join(' and ')}
        onMouseLeave={() => setHover(null)}
        onMouseMove={(e) => {
          const box = e.currentTarget.getBoundingClientRect()
          const x = ((e.clientX - box.left) / box.width) * WIDTH
          const i = step ? Math.round((x - PAD.left) / step) : 0
          setHover(Math.min(Math.max(i, 0), dates.length - 1))
        }}
      >
        <Axis max={max} format={format} />
        {hover !== null && (
          <line
            x1={xAt(hover)}
            x2={xAt(hover)}
            y1={PAD.top}
            y2={PAD.top + PLOT_H}
            stroke="#94a3b8"
          />
        )}
        {series.map((s, k) => {
          const pts = s.values
            .map((v, i) => (v === null ? null : `${xAt(i)},${yAt(v)}`))
            .filter(Boolean)
          const lastIndex = s.values.findLastIndex((v) => v !== null)
          const last = lastIndex >= 0 ? s.values[lastIndex] : null
          return (
            <g key={s.name}>
              <polyline points={pts.join(' ')} fill="none" stroke={SERIES[k]} strokeWidth={2} />
              {s.values.map((v, i) =>
                v === null ? null : (
                  <circle
                    key={i}
                    cx={xAt(i)}
                    cy={yAt(v)}
                    r={4}
                    fill={SERIES[k]}
                    stroke="#fff"
                    strokeWidth={2}
                  />
                ),
              )}
              {last !== null && dates.length > 1 && (
                <text
                  x={xAt(lastIndex) + 8}
                  y={yAt(last) + 3}
                  className="text-[10px]"
                  fill="#191919"
                >
                  {s.name}
                </text>
              )}
            </g>
          )
        })}
        {dates.map((d, i) =>
          i === 0 || i === dates.length - 1 || dates.length <= 8 ? (
            <text
              key={d}
              x={xAt(i)}
              y={HEIGHT - 6}
              textAnchor="middle"
              className="text-[10px]"
              fill="#666666"
            >
              {shortDate(d)}
            </text>
          ) : null,
        )}
      </svg>
      {hover !== null && (
        <Tooltip
          x={xAt(hover)}
          y={PAD.top + 4}
          lines={[
            shortDate(dates[hover]),
            ...series.map(
              (s) =>
                `${s.name}: ${s.values[hover] === null ? '–' : format(s.values[hover] as number)}`,
            ),
          ]}
        />
      )}
    </div>
  )
}

/** Counts by category as horizontal bars, each labelled with its name and value. */
export function CountBars({
  counts,
  labels,
}: {
  counts: Record<string, number>
  labels?: Record<string, string>
}) {
  const entries = Object.entries(counts).sort((a, b) => b[1] - a[1])
  const max = Math.max(1, ...entries.map(([, v]) => v))
  if (entries.length === 0) return <p className="text-sm text-slate-500">None yet.</p>
  return (
    <ul className="space-y-2">
      {entries.map(([key, value]) => (
        <li key={key} title={`${labels?.[key] ?? key}: ${value}`}>
          <div className="mb-0.5 flex justify-between text-xs text-slate-600">
            <span>{labels?.[key] ?? key}</span>
            <span className="tabular-nums">{value}</span>
          </div>
          <div className="h-2 rounded-full bg-slate-100">
            <div
              className="h-2 rounded-full"
              style={{ width: `${(value / max) * 100}%`, background: SERIES[0] }}
            />
          </div>
        </li>
      ))}
    </ul>
  )
}
