# 1540. K 次操作转变字符串

[力扣中国站原题](https://leetcode.cn/problems/can-convert-string-in-k-moves/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1501-1600.md)

第 i 次操作可把某个尚未处理的字符循环前移 i 位，判断能否在 k 次内把源串变成目标串。

## 按位移余数分配互不重复的操作时刻

计算每个位置所需的循环位移 d。相同 d 的位置依次安排在 d、d+26、d+52 等时刻，只需检查下一个时刻是否超出上限。

## 为什么成立

不同余数的可用时刻互不相交。每一组依次使用最早的可用时刻已经最紧凑，若仍超时就不可能有其他安排。

## Python 3 实现

```python
class Solution:
    def canConvertString(self, s, t, k):
        if len(s) != len(t):
            return False
        used = [0] * 26
        for a, b in zip(s, t):
            delta = (ord(b) - ord(a)) % 26
            if delta:
                if delta + 26 * used[delta] > k:
                    return False
                used[delta] += 1
        return True
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

原本相同的字符不需要操作，不应占用余数为零的时刻。先检查两个字符串的长度。

本地通过 3 组公开输入和 66 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

哈希表 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
