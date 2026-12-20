class PeekingIterator:
    def __init__(self, iterator):
        self.data = iterator
        self.ready = False
        self.preview = None

    def peek(self):
        if not self.ready:
            self.preview = self.data.next()
            self.ready = True
        return self.preview

    def next(self):
        if self.ready:
            self.ready = False
            return self.preview
        return self.data.next()

    def hasNext(self):
        return self.ready or self.data.hasNext()
