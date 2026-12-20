class NestedIterator:
    def __init__(self, nestedList):
        self.stack = [iter(nestedList)]
        self.buffer = None

    def next(self):
        if self.buffer is None:
            self.hasNext()
        value = self.buffer
        self.buffer = None
        return value

    def hasNext(self):
        if self.buffer is not None:
            return True
        while self.stack:
            item = next(self.stack[-1], None)
            if item is None:
                self.stack.pop()
            elif item.isInteger():
                self.buffer = item.getInteger()
                return True
            else:
                self.stack.append(iter(item.getList()))
        return False
