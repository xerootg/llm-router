// SPDX-License-Identifier: AGPL-3.0-only

package balancer

import (
	"container/list"
	"time"
)

// affinityCache remembers which backend last served a conversation key. It is
// a bounded LRU with a TTL; callers hold the balancer lock.
type affinityCache struct {
	ttl time.Duration
	max int
	ll  *list.List
	m   map[string]*list.Element
}

type affinityEntry struct {
	key     string
	backend string
	// prompt is the prompt estimate of the request that last used the entry,
	// so the next request's uncached work can be estimated as its growth.
	prompt  int
	expires time.Time
}

func newAffinityCache(ttl time.Duration, maxEntries int) *affinityCache {
	return &affinityCache{ttl: ttl, max: maxEntries, ll: list.New(), m: map[string]*list.Element{}}
}

// lookup returns the entry's backend and its last prompt estimate (0 without
// a live entry).
func (c *affinityCache) lookup(key string, now time.Time) (string, int) {
	if key == "" {
		return "", 0
	}
	e, ok := c.m[key]
	if !ok {
		return "", 0
	}
	ent := e.Value.(*affinityEntry)
	if now.After(ent.expires) {
		c.ll.Remove(e)
		delete(c.m, key)
		return "", 0
	}
	return ent.backend, ent.prompt
}

func (c *affinityCache) put(key, backend string, prompt int, now time.Time) {
	if key == "" || c.max <= 0 {
		return
	}
	if e, ok := c.m[key]; ok {
		ent := e.Value.(*affinityEntry)
		if ent.backend == backend && !now.After(ent.expires) {
			// Parallel requests of one conversation release out of order; the
			// largest prompt bounds what the backend's cache can hold, so a
			// lower one must not shrink the estimate (it would overstate the
			// next request's uncached work). An expired entry starts over.
			prompt = max(ent.prompt, prompt)
		}
		ent.backend, ent.prompt, ent.expires = backend, prompt, now.Add(c.ttl)
		c.ll.MoveToFront(e)
		return
	}
	c.m[key] = c.ll.PushFront(&affinityEntry{key: key, backend: backend, prompt: prompt, expires: now.Add(c.ttl)})
	for c.ll.Len() > c.max {
		old := c.ll.Back()
		c.ll.Remove(old)
		delete(c.m, old.Value.(*affinityEntry).key)
	}
}

func (c *affinityCache) len() int { return c.ll.Len() }
