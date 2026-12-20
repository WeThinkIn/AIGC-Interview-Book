class LockingTree:
    def __init__(self, parent):
        self.parent = parent
        self.owner = [0] * len(parent)
        self.children = [[] for _ in parent]
        for i in range(1, len(parent)):
            self.children[parent[i]].append(i)

    def lock(self, num, user):
        if self.owner[num]:
            return False
        self.owner[num] = user
        return True

    def unlock(self, num, user):
        if self.owner[num] != user:
            return False
        self.owner[num] = 0
        return True

    def upgrade(self, num, user):
        p = num
        while p >= 0:
            if self.owner[p]:
                return False
            p = self.parent[p]
        stack = self.children[num].copy()
        found = False
        while stack:
            x = stack.pop()
            if self.owner[x]:
                self.owner[x] = 0
                found = True
            stack.extend(self.children[x])
        if found:
            self.owner[num] = user
        return found
