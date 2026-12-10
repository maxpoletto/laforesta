/** Transient list state belongs to stable item IDs, never displayed names. */
export class MapListState {
  filter = '';
  scrollTop = 0;
  rows = [];
  groupVisible = true;
  hidden = new Set();

  reconcile(rows) {
    this.rows = rows;
    const ids = new Set(rows.map(row => String(row.id)));
    this.hidden = new Set([...this.hidden].filter(id => ids.has(id)));
  }

  chosen(id) { return !this.hidden.has(String(id)); }
  visible(id) { return this.groupVisible && this.chosen(id); }

  setChosen(id, show) {
    if (show) this.hidden.delete(String(id));
    else this.hidden.add(String(id));
  }

  setMatching(show) {
    for (const row of this.rows) if (this.matches(row.name)) this.setChosen(row.id, show);
  }

  selection() {
    const matching = this.rows.filter(row => this.matches(row.name));
    return {
      count: matching.length,
      chosen: matching.filter(row => this.chosen(row.id)).length,
      totalChosen: this.rows.filter(row => this.chosen(row.id)).length,
    };
  }

  matches(name) {
    return name.toLocaleLowerCase().includes(this.filter.trim().toLocaleLowerCase());
  }

  reveal(name) {
    if (this.matches(name)) return false;
    this.filter = '';
    return true;
  }
}
