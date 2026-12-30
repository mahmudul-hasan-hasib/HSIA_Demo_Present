import { useId, useState } from "react"
import { motion, useReducedMotion } from "motion/react"
import { HugeiconsIcon } from "@hugeicons/react"
import { Cancel01Icon, Search01Icon } from "@hugeicons/core-free-icons"
import { cn } from "@/lib/utils"

type MorphingInputProps = {
  value: string
  onChange: (value: string) => void
  onSubmit?: () => void
  placeholder?: string
  disabled?: boolean
  ariaLabel: string
  className?: string
}

export function MorphingInput({
  value,
  onChange,
  onSubmit,
  placeholder = "Search...",
  disabled = false,
  ariaLabel,
  className,
}: MorphingInputProps) {
  const id = useId()
  const [focused, setFocused] = useState(false)
  const reduceMotion = useReducedMotion()
  const active = focused || value.length > 0

  return (
    <motion.form
      role="search"
      aria-label={ariaLabel}
      layout={!reduceMotion}
      transition={{ type: "spring", stiffness: 420, damping: 32, mass: 0.7 }}
      onSubmit={(e) => {
        e.preventDefault()
        onSubmit?.()
      }}
      className={cn(
        "group relative flex min-h-11 w-full items-center gap-2 rounded-lg border px-3 text-slate-100",
        "border-edge bg-field transition-[border-color,box-shadow,background-color] duration-200",
        "focus-within:border-signal/70 focus-within:ring-2 focus-within:ring-signal/20",
        disabled && "opacity-60",
        className,
      )}
    >
      <label htmlFor={id} className="sr-only">
        {ariaLabel}
      </label>
      <motion.span
        aria-hidden="true"
        animate={reduceMotion ? undefined : { scale: active ? 1 : 0.96, opacity: active ? 1 : 0.82 }}
        transition={{ duration: 0.18 }}
        className="grid shrink-0 place-items-center text-muted group-focus-within:text-signal"
      >
        <HugeiconsIcon icon={Search01Icon} size={16} strokeWidth={1.8} />
      </motion.span>
      <input
        id={id}
        type="search"
        value={value}
        disabled={disabled}
        placeholder={placeholder}
        aria-label={ariaLabel}
        onFocus={() => setFocused(true)}
        onBlur={() => setFocused(false)}
        onChange={(e) => onChange(e.target.value)}
        className="min-h-11 min-w-0 flex-1 bg-transparent text-sm text-slate-100 placeholder:text-muted outline-none disabled:cursor-not-allowed [&::-webkit-search-cancel-button]:hidden [&::-webkit-search-decoration]:hidden"
      />
      <motion.button
        type="button"
        aria-label="Clear search"
        tabIndex={value ? 0 : -1}
        initial={false}
        animate={value ? { opacity: 1, scale: 1, x: 0 } : { opacity: 0, scale: 0.82, x: 6 }}
        transition={{ duration: 0.16 }}
        onClick={() => onChange("")}
        className={cn(
          "grid size-7 shrink-0 place-items-center rounded-md text-muted hover:bg-white/8 hover:text-slate-100",
          !value && "pointer-events-none",
        )}
      >
        <HugeiconsIcon icon={Cancel01Icon} size={15} strokeWidth={1.8} />
      </motion.button>
    </motion.form>
  )
}
