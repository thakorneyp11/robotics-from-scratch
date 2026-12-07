// Phone-layout helpers shared by the lab's pages (kept out of .tsx files for fast refresh).
import { useEffect, useState } from 'react'

const NARROW = '(max-width: 899px)'

/** True under 900 px wide: the same breakpoint as the `max-[899px]:` classes. */
export function useNarrow(): boolean {
  const [narrow, setNarrow] = useState(() => typeof window !== 'undefined' && window.matchMedia(NARROW).matches)
  useEffect(() => {
    const mq = window.matchMedia(NARROW)
    const on = () => setNarrow(mq.matches)
    mq.addEventListener('change', on)
    return () => mq.removeEventListener('change', on)
  }, [])
  return narrow
}

/** The pinned view's height on a phone: the tab strip and a section get the rest. */
export const VIEW_H = 'max-[899px]:h-[40svh] max-[899px]:min-h-[200px]'

/** The four loop stages' short names for the phone's Inside tab (one control step, in order). */
export const INSIDE_SHORT = ['Sense', 'Observe', 'Policy', 'Act']

// A phone held sideways (under 500 px tall): the view and the sections sit side by side instead.
// Whole literals, so Tailwind's scanner sees every class.
/** On the page's outer column: lay out as a row when sideways. */
export const LAND_ROW = '[@media(max-height:500px)_and_(orientation:landscape)]:flex-row'
/** On the pinned view (or its column): take the left 55 % at full height when sideways. */
export const LAND_VIEW = '[@media(max-height:500px)_and_(orientation:landscape)]:!h-auto [@media(max-height:500px)_and_(orientation:landscape)]:!min-h-0 [@media(max-height:500px)_and_(orientation:landscape)]:flex-[55]'
/** On the tabs: the right 45 %, a hairline on the left instead of on top. */
export const LAND_TABS = '[@media(max-height:500px)_and_(orientation:landscape)]:flex-[45] [@media(max-height:500px)_and_(orientation:landscape)]:border-t-0 [@media(max-height:500px)_and_(orientation:landscape)]:border-l'
