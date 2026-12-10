/** Transient list state belongs to stable item IDs, never displayed names. */
export class MapListState {
  filter = '';
  scrollTop = 0;
  rows = [];

  reconcile(rows) { this.rows = rows; }

  matches(name) {
    return name.toLocaleLowerCase().includes(this.filter.trim().toLocaleLowerCase());
  }

  reveal(name) {
    if (this.matches(name)) return false;
    this.filter = '';
    return true;
  }
}
