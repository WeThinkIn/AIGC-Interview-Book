class NestedIterator:
    def __init__(self, nestedList):
        pending = list(reversed(nestedList))
        flat = []
        while pending:
            item = pending.pop()
            if item.isInteger():
                flat.append(item.getInteger())
            else:
                pending.extend(reversed(item.getList()))
        self.values = flat
        self.i = 0

    def next(self):
        i = self.i
        self.i = i + 1
        return self.values[i]

    def hasNext(self):
        return self.i < len(self.values)
