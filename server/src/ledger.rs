//! The ledger: for each run, rank and attempt, the numbered record in the store of the files committed, the
//! source ranges received and the findings (conflicts, gaps, late rows). Each entry is an object created
//! once and never rewritten. Empty until the store lane fills it.
