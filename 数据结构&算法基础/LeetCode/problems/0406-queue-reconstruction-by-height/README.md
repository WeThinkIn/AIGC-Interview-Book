# 406. 根据身高重建队列

[力扣中国站原题](https://leetcode.cn/problems/queue-reconstruction-by-height/) · 中等 · [主实现](solution.py) · [对照实现](alternative.py) · [同组题目](../../catalog/0401-0500.md)

本次实测优先选用[对照实现](alternative.py)。时间和内存两项均不低于另一版，至少一项更高。[本题判题记录](https://leetcode.cn/problems/queue-reconstruction-by-height/submissions/764146799/)已核对 36/36 个用例。运行时间 4 ms，击败 **58.74%**，内存 19.5 MB，击败 44.64%。 [查看同语言对比](../../官方判题.md)

根据身高和前方不矮于本人者的人数重建队列。

## 按身高升序选择第 k+1 个空位

身高从小到大处理，同高者按 k 降序。树状数组记录各位置是否空闲，用二进制提升找到第 k+1 个空位，放入后将该位置减一。

## 为什么成立

已排好的矮个子不计入 k。更高者尚未放置，同高而 k 更大的已站在后面，因此当前人之前的 k 个空位将恰好由符合条件的人填入。

## Python 3 实现

```python
class Solution:
    def reconstructQueue(self, people):
        n = len(people)
        people.sort(key=lambda p: (p[0], -p[1]))
        bit = [i & -i for i in range(n + 1)]
        out = [None] * n
        highest = 1 << (n.bit_length() - 1)
        for person in people:
            k = person[1] + 1
            pos = 0
            step = highest
            while step:
                nxt = pos + step
                if nxt <= n and bit[nxt] < k:
                    k -= bit[nxt]
                    pos = nxt
                step >>= 1
            out[pos] = person
            pos += 1
            while pos <= n:
                bit[pos] -= 1
                pos += pos & -pos
        return out
```

时间为 O(n log n)，辅助空间为 O(n)。

## 对照实现 · 按身高递减直接在序列中插入

身高从高到低排序，同高的人按要求的前方人数递增排列。把每个人插到对应下标处。

当前队列中所有人都不比新加入者矮，插入位置就是要求的计数。后来的矮个子不影响已经排好的人，同高者因下标更大也不会插到他们之前。

时间为 O(n²)，辅助空间为 O(n)，含排序临时空间。列表移动在底层批量完成，可能适合本题规模。最坏时间复杂度较高，规模继续扩大时主版树状数组更有优势。

```python
class Solution:
    def reconstructQueue(self, people):
        people.sort(key=lambda p: (-p[0], p[1]))
        ans = []
        for p in people:
            ans.insert(p[1], p)
        return ans
```

## 边界与验证

同高者要先放 k 大的人，否则先占据前方空位会改变后续同高者的计数。

本地通过 2 组公开输入和 65 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

树状数组 · 线段树 · 数组 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
