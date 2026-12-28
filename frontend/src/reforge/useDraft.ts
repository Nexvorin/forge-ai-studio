import { useCallback, useLayoutEffect, useState, type Dispatch, type SetStateAction } from 'react'
import { useStudio } from '../studio'

// Session-only draft values. Never put documents, camera frames or credentials here.
// Each library is isolated, and unmounting a route retains only the last few forms.
const drafts = new Map<string,unknown>()
const limit = 48
export function useDraft<T>(key:string, initial:T|(()=>T)): [T, Dispatch<SetStateAction<T>>] {
  const {state:{root}} = useStudio()
  const scope = JSON.stringify([root,key])
  const read = () => drafts.has(scope) ? drafts.get(scope) as T :
    typeof initial==='function' ? (initial as ()=>T)() : initial
  const [slot, set] = useState(()=>({scope, value:read()}))
  if (slot.scope!==scope) set({scope, value:read()})
  useLayoutEffect(()=>{
    if (slot.scope!==scope) return
    drafts.delete(scope)
    drafts.set(scope, slot.value)
    if (drafts.size>limit) drafts.delete(drafts.keys().next().value!)
  },[scope,slot])
  const change = useCallback<Dispatch<SetStateAction<T>>>(next=>set(prev=>prev.scope!==scope ? prev : ({
    scope, value:typeof next==='function' ? (next as (old:T)=>T)(prev.value) : next
  })),[scope])
  return [slot.value,change]
}
