// SPDX-License-Identifier: AGPL-3.0-only

package fwesignals

import "strconv"

// Pin names one slot at one epoch of one server instance (§Slot pinning): a
// request sent with this fwe_slot runs in that slot only while the slot is
// still idle at that epoch of that instance, and is refused otherwise. Every
// field of a pin the router sends comes from one usable signals body — the
// instance the body named, a slot it showed idle, the epoch it showed for
// that slot — so a pin is never assembled from two bodies or from a guess.
type Pin struct {
	// Instance is the server's 16-lower-case-hex instance from the body the
	// pin was read from.
	Instance string
	// ID is the slot's conversation index in the same body.
	ID int64
	// Epoch is the slot's admission number in the same body.
	Epoch uint64
}

// JSON renders the fwe_slot object: {"instance":"…","id":N,"epoch":E}. The
// instance is hex by construction (Parse only sets Signals.Instance when it
// is), so it needs no JSON escaping.
func (p Pin) JSON() []byte {
	b := make([]byte, 0, len(p.Instance)+len(`{"instance":"","id":0,"epoch":0}`)+20)
	b = append(b, `{"instance":"`...)
	b = append(b, p.Instance...)
	b = append(b, `","id":`...)
	b = strconv.AppendInt(b, p.ID, 10)
	b = append(b, `,"epoch":`...)
	b = strconv.AppendUint(b, p.Epoch, 10)
	b = append(b, '}')
	return b
}

// Spent reports whether the router has already sent a pin for slot id at
// epoch and does not yet know the pair free again: the request it named is
// still in flight, so a second pin to the same pair would be refused 409 at
// the engine and a credit counted on it could be lost (§Slot pinning, the
// spent set). A nil Spent spends nothing.
type Spent func(id int64, epoch uint64) bool
