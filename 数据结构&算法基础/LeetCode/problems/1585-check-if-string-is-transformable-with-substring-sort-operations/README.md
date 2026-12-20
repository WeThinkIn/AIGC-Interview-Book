# 1585. 检查字符串是否可以通过排序子字符串得到另一个字符串

[力扣中国站原题](https://leetcode.cn/problems/check-if-string-is-transformable-with-substring-sort-operations/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1501-1600.md)

判断能否通过反复把任意连续子串升序排序，将数字串 s 变成 t。

## 按目标顺序提取数位并检查较小数位的阻挡

保存每个数字出现位置的队列。依次取目标需要数字的最早剩余位置，检查它前面是否还留有更小的数字。

## 为什么成立

升序排序不可能让较大数字越过前方较小数字。若没有这种阻挡，所选数位可以借助连续的相邻逆序交换移到当前首位，每次交换都符合允许的操作。

## Python 3 实现

```python
from collections import deque


class Solution:
    def isTransformable(self, s, t):
        positions = [deque() for _ in range(10)]
        for i, c in enumerate(s):
            positions[int(c)].append(i)
        for c in t:
            d = int(c)
            if not positions[d]:
                return False
            pos = positions[d].popleft()
            for x in range(d):
                if positions[x] and positions[x][0] < pos:
                    return False
        return True
```

时间为 O(10n)，辅助空间为 O(n)。

## 边界与验证

重复数字按出现顺序使用即可。若某个数字已耗尽，直接判定失败。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 字符串 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
