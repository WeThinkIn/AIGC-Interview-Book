# 763. 划分字母区间

[中国站原题](https://leetcode.cn/problems/partition-labels/) · 贪心算法 · 中等 · [主实现](solution.py) · [对照实现](alternative.py) · [题单](../../README.md)

本次实测优先选用[对照实现](alternative.py)。时间击败百分比更高，这一版的内存击败百分比较低。[本题判题记录](https://leetcode.cn/problems/partition-labels/submissions/764032770/)已核对 118/118 个用例。运行时间 1 ms，击败 **95.08%**，内存 19 MB，击败 72.62%。 [查看同语言对比](../../官方判题.md)

把字符串切成尽可能多的连续片段，每种字符只能出现在一个片段中。

## 把片段右端扩展到所有已见字符的最后位置

第一遍记录每个字符最后出现的下标。第二遍维护当前段必须覆盖的最远位置，遇到新字符时取它的最后位置和既有边界的较大者。到达边界即可切分。

## 为什么成立

边界之前总有某个已经出现的字符在后面还会出现，提前切分会违反要求。到达边界时，当前段涉及的字符都已结束，立刻切分为剩余部分保留最多选择。

## Python 3

```python
class Solution:
    def partitionLabels(self, s: str):
        last = {ch: i for i, ch in enumerate(s)}
        result = []
        start = end = 0
        for i, ch in enumerate(s):
            end = max(end, last[ch])
            if i == end:
                result.append(i - start + 1)
                start = i + 1
        return result
```

时间为 O(n)，辅助空间为 O(d)。

## 对照实现 · 用每个字符的最后位置扩展分段

对每种字符调用内建反向查找。以段首字符的最后位置为暂定终点，遇到覆盖范围更远的字符就扩展到那个位置。

当前段内任何字符的最后位置都必须留在本段。终点只在约束要求时扩大，最终取得最靠左的合法切点。

时间为 O(σn) 上界，固定字符集时 O(n)，辅助空间为 O(σ)。σ 为不同字符数，题目中至多二十六。若字符集很大，单次正向扫描记录最后位置更合适。

```python
class Solution:
    def partitionLabels(self, s):
        last = {ch: s.rfind(ch) for ch in set(s)}
        answer = []
        start = 0
        while start < len(s):
            stop = last[s[start]]
            i = start + 1
            while i < stop:
                right = last[s[i]]
                if right > stop:
                    stop = right
                i += 1
            answer.append(stop - start + 1)
            start = stop + 1
        return answer
```

## 边界与验证

右边界要随扫描不断扩大。d 为不同字符数，若只允许小写字母则至多为 26。

本地已核对 2 组公开输入和 45 组补充用例。已核对力扣中国站的判题结果。 [核对记录](verification.json)

[上一题 · 跳跃游戏 II](../0045-jump-game-ii/README.md) · [下一题 · 爬楼梯](../0070-climbing-stairs/README.md)
