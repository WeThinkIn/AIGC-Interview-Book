class MyLinkedList:
    class Item:
        __slots__ = ("val", "prev", "next")

        def __init__(self, val):
            self.val = val

    def __init__(self):
        self.dummy = self.Item(0)
        self.dummy.next = self.dummy.prev = self.dummy
        self.size = 0

    def _at(self, index):
        if index < self.size // 2:
            node = self.dummy.next
            for _ in range(index):
                node = node.next
        else:
            node = self.dummy
            for _ in range(self.size - index):
                node = node.prev
        return node

    def get(self, index):
        return self._at(index).val if 0 <= index < self.size else -1

    def addAtHead(self, val):
        self.addAtIndex(0, val)

    def addAtTail(self, val):
        self.addAtIndex(self.size, val)

    def addAtIndex(self, index, val):
        if not 0 <= index <= self.size:
            return
        right = self._at(index)
        node = self.Item(val)
        node.prev, node.next = right.prev, right
        right.prev.next = node
        right.prev = node
        self.size += 1

    def deleteAtIndex(self, index):
        if not 0 <= index < self.size:
            return
        node = self._at(index)
        node.prev.next = node.next
        node.next.prev = node.prev
        self.size -= 1
