# 2337. 移动片段得到字符串

[力扣中国站原题](https://leetcode.cn/problems/move-pieces-to-obtain-a-string/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2301-2400.md)

L 只能向左进入空格，R 只能向右进入空格，判断能否从初始布局移动到目标布局。

## 按非空片段的次序逐个核对方向

同时跳过两个串的空格，依次匹配非空字符。要求种类完全相同，且每个 L 的目标下标不比原下标大，每个 R 的目标下标不比原下标小。

## 为什么成立

片段无法相互穿越，因此匹配顺序固定，方向约束也是必要的。满足时可先从左到右安放所有向左的片段，再从右到左安放所有向右的片段。次序一致保证各自的移动区间不会被其他未安放片段堵住。

## Python 3 实现

```python
class Solution:
    def canChange(self, start, target):
        i = 0
        n = len(start)
        for j, ch in enumerate(target):
            if ch == "_":
                continue
            while i < n and start[i] == "_":
                i += 1
            if i == n or start[i] != ch:
                return False
            if ch == "L" and i < j or ch == "R" and i > j:
                return False
            i += 1
        while i < n and start[i] == "_":
            i += 1
        return i == n
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

目标串扫描完后若原串还有未匹配字符就失败。两串全是空格时可保持不动。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

双指针 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
