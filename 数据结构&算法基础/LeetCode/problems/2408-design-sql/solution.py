from collections import OrderedDict


class SQL:
    def __init__(self, names, columns):
        self.width = dict(zip(names, columns))
        self.rows = {name: OrderedDict() for name in names}
        self.next_id = dict.fromkeys(names, 1)

    def ins(self, name, row):
        if self.width.get(name) != len(row):
            return False
        key = self.next_id[name]
        self.rows[name][key] = tuple(row)
        self.next_id[name] = key + 1
        return True

    def rmv(self, name, rowId):
        if name in self.rows:
            self.rows[name].pop(rowId, None)

    def sel(self, name, rowId, columnId):
        row = self.rows.get(name, {}).get(rowId)
        if row is None or not 1 <= columnId <= len(row):
            return "<null>"
        return row[columnId - 1]

    def exp(self, name):
        return [",".join((str(i), *row)) for i, row in self.rows.get(name, {}).items()]
