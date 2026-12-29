//! Several conversations with one model. Each has a seat, and the graphics card
//! works for one at a time. What the model remembers of the others waits in normal
//! memory, so nobody has to read a conversation twice.

use super::{Loaded, gpu::Gpu, gpu::free_ram, model::Away, vision::Placed};
use anyhow::Result;
use std::{collections::HashMap, sync::Arc, time::Instant};

/// Conversations that are remembered at most, with the one on the card.
const SEATS: usize = 8;
/// Bytes of normal memory they may take up, and what stays free for other programs.
const MOST: usize = 3 << 30;
const FREE: usize = 3 << 30;

pub struct Seat {
    pub id: u64,
    /// A request is working with it.
    pub taken: bool,
    used: Instant,
    /// Tokens the cache holds, so a continued chat only reads what is new.
    pub seen: Vec<u32>,
    /// Where the saved running memories belong, or 0.
    pub saved: usize,
    /// The vectors of its latest pictures, by their first token.
    pub pictures: HashMap<u32, Arc<Vec<f32>>>,
    scene: Vec<Placed>,
    away: Away,
}

impl Seat {
    pub fn new(id: u64) -> Self {
        Self {
            id,
            taken: false,
            used: Instant::now(),
            seen: vec![],
            saved: 0,
            pictures: HashMap::new(),
            scene: vec![],
            away: Away::default(),
        }
    }

    /// How many of these tokens it doesn't have to read again.
    fn knows(&self, tokens: &[u32], memory: bool) -> usize {
        let same = self.seen.iter().zip(tokens);
        let same = same.take_while(|(a, b)| a == b).count();
        let same = same.min(tokens.len().saturating_sub(1));
        match () {
            _ if !memory || same >= self.seen.len() => same,
            _ if self.saved > 0 && same >= self.saved => self.saved,
            _ => 0,
        }
    }

    /// The same conversation goes on, or there is little to lose.
    fn goes_on(&self, known: usize) -> bool {
        self.seen.len() < 256 || known * 2 >= self.seen.len()
    }
}

impl Loaded {
    fn new_id(&self) -> u64 {
        let others = self.others.iter().map(|s| s.id);
        others.chain([self.seat.id]).max().unwrap_or(0) + 1
    }

    /// Bytes the present conversation takes up on the card.
    pub fn weighs(&self) -> usize {
        self.model.remembers(self.seat.seen.len())
    }

    /// Makes room in normal memory for the present conversation, if need be by
    /// forgetting old ones. False if only running ones are left.
    fn make_room(&mut self) -> bool {
        let need = self.weighs();
        loop {
            let held: usize = self.others.iter().map(|s| s.away.bytes()).sum();
            let free = free_ram().map_or(usize::MAX, |f| f as usize);
            let most = MOST.min(held.saturating_add(free).saturating_sub(FREE));
            if held + need <= most && self.others.len() + 1 < SEATS {
                return true;
            }
            let idle = self.others.iter().enumerate().filter(|(_, s)| !s.taken);
            let Some((oldest, _)) = idle.min_by_key(|(_, s)| s.used) else {
                return false;
            };
            self.others.swap_remove(oldest);
        }
    }

    /// Clears the card for another conversation. It still holds this one's keys and
    /// values, which the next may share.
    fn leave(&mut self, gpu: &Gpu) -> Result<()> {
        let mut seat = Seat::new(self.new_id());
        std::mem::swap(&mut seat, &mut self.seat);
        seat.scene = std::mem::take(&mut self.model.scene);
        let len = seat.seen.len();
        let done = self.model.put_away(gpu, &mut seat.away, len);
        match done {
            Ok(()) => self.others.push(seat),
            Err(_) => self.model.start_empty(),
        }
        done
    }

    /// Goes on with a conversation that was put away.
    pub fn sit(&mut self, gpu: &Gpu, id: u64) -> Result<()> {
        if self.seat.id == id {
            return Ok(());
        }
        let at = self.others.iter().position(|s| s.id == id);
        let at = at.ok_or(anyhow::anyhow!("the conversation is gone"))?;
        let mut seat = self.others.swap_remove(at);
        if self.seat.taken || !self.seat.seen.is_empty() {
            self.leave(gpu)?;
        }
        let len = seat.seen.len();
        self.model.bring_back(gpu, &mut seat.away, len);
        self.model.scene = std::mem::take(&mut seat.scene);
        self.seat = seat;
        Ok(())
    }

    /// Finds the best seat for a new prompt and sits down. Returns its number, or
    /// nothing if there is no room until another request is done.
    pub fn choose(&mut self, gpu: &Gpu, tokens: &[u32]) -> Result<Option<u64>> {
        let memory = self.model.has_memory();
        let all = || self.others.iter().chain([&self.seat]);
        let known = |s: &Seat| (s.knows(tokens, memory), s.id);
        // One that is free may go on. Any may share its beginning.
        let free = all().filter(|s| !s.taken).max_by_key(|s| known(s));
        let any = all().max_by_key(|s| known(s));
        let any = any.map(known).expect("there is always one");
        let go_on = free.filter(|s| {
            let (n, _) = known(s);
            // Another one may share more, such as long instructions.
            s.goes_on(n) && (n + 256 > any.0 || !self.model.shares())
        });
        if let Some(id) = go_on.map(|s| s.id) {
            if id != self.seat.id && !self.fits_beside(id) {
                return Ok(None);
            }
            self.sit(gpu, id)?;
        } else if self.make_room() {
            let (share, id) = any;
            let share = share > 0 && self.model.shares();
            // The room may have come from the one to share with.
            let here = self.seat.id == id;
            self.leave(gpu)?;
            let from = self.others.iter().find(|s| s.id == id).filter(|_| share);
            if let Some(from) = from {
                let len = from.seen.len();
                if !here {
                    self.model.copy_back(gpu, &from.away, len);
                }
                self.seat.seen = from.seen.clone();
                self.seat.saved = from.saved;
                self.seat.pictures = from.pictures.clone();
            } else {
                self.model.start_empty();
            }
        } else if self.seat.taken {
            return Ok(None);
        }
        // Without room for a second one, the present one gives way.
        self.seat.taken = true;
        self.seat.used = Instant::now();
        Ok(Some(self.seat.id))
    }

    /// Whether the present conversation can be put away to go on with that one.
    fn fits_beside(&mut self, id: u64) -> bool {
        let at = self.others.iter().position(|s| s.id == id);
        let was = at.map(|i| std::mem::replace(&mut self.others[i].taken, true));
        let fits = self.make_room();
        if let (Some(s), Some(was)) = (self.others.iter_mut().find(|s| s.id == id), was) {
            s.taken = was;
        }
        if !fits && !self.seat.taken {
            // It isn't in use, so it can go.
            self.seat.seen.clear();
            return true;
        }
        fits
    }

    /// The request that used this seat is done. Without `keep`, what it holds can't
    /// be trusted.
    pub fn free(&mut self, id: u64, keep: bool) {
        if let Some(i) = self.others.iter().position(|s| s.id == id && !keep) {
            self.others.swap_remove(i);
            return;
        }
        for s in self.others.iter_mut().chain([&mut self.seat]) {
            if s.id == id {
                (s.taken, s.used) = (false, Instant::now());
                if !keep {
                    s.seen.clear();
                }
            }
        }
    }

    /// Keeps the first `same` tokens, or fewer if the model can't go back there.
    pub fn go_back(&mut self, gpu: &Gpu, same: usize) {
        let seat = &mut self.seat;
        let keep = if !self.model.has_memory() || (same > 0 && same >= seat.seen.len()) {
            same
        } else if seat.saved > 0 && same >= seat.saved {
            self.model.restore_memory(gpu);
            seat.saved
        } else {
            self.model.clear_memory(gpu);
            seat.saved = 0;
            0
        };
        seat.seen.truncate(keep);
        seat.away.changed_from(keep);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn knows_what_was_read() {
        let mut s = Seat::new(1);
        s.seen = vec![1, 2, 3, 4, 5, 6];
        assert_eq!(s.knows(&[1, 2, 3, 9, 9], false), 3);
        // The last one is always read again.
        assert_eq!(s.knows(&[1, 2, 3], false), 2);
        // A running memory only goes on from its end or from where it was saved.
        assert_eq!(s.knows(&[1, 2, 3, 4, 5, 6, 7], true), 6);
        assert_eq!(s.knows(&[1, 2, 3, 4, 9, 9], true), 0);
        s.saved = 3;
        assert_eq!(s.knows(&[1, 2, 3, 4, 9, 9], true), 3);
        s.seen = vec![0; 1000];
        assert!(s.goes_on(600) && !s.goes_on(300));
    }
}
