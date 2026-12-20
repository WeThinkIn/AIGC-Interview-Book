# 1550. 存在连续三个奇数的数组

[力扣中国站原题](https://leetcode.cn/problems/three-consecutive-odds/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1501-1600.md)

判断数组中是否存在连续三个奇数。

## 维护当前连续奇数个数

遇到奇数时把连续长度加一，遇到偶数清零，达到三时立即返回。

## 为什么成立

扫描后计数始终是以当前下标结束的最长连续奇数段长度。任何连续三项都会在第三个位置让计数达到三。

## Python 3 实现

```python
class Solution:
    def threeConsecutiveOdds(self, arr):
        count = 0
        for x in arr:
            if x & 1:
                count += 1
                if count == 3:
                    return True
            else:
                count = 0
        return False
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

数组不足三项时无法满足条件。更长的连续段在首次达到三时就可结束判断。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
