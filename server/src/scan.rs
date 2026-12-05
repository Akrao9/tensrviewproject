//! Reads over an explicit list of part files with DataFusion (feature `query`). Empty until the reader lane
//! fills it.

// The engine is named so the feature's build links it before anything here calls it.
use datafusion as _;
