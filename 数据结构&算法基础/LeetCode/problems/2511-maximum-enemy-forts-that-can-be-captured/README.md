# 2511. 最多可以摧毁的敌人城堡数目

[力扣中国站原题](https://leetcode.cn/problems/maximum-enemy-forts-that-can-be-captured/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2501-2600.md)

从自己控制的城堡走到一个空位，沿途只能经过敌方城堡，求最多能摧毁多少座。

## 比较相邻非零位置之间的敌方城堡数

跳过表示敌方城堡的零，只记录最近的非零位置。当当前非零值和上一个符号相反时，计算两下标之间的格子数。

## 为什么成立

合法起点与终点分别为一和负一，中间全部为零，故两个端点恰好是非零序列里相邻且相反的两项。这样的每个区间都能从自有城堡向空位移动。

## Python 3 实现

```python
class Solution:
    def captureForts(self, forts):
        last = -1
        best = 0
        for i, x in enumerate(forts):
            if x:
                if last >= 0 and forts[last] != x:
                    best = max(best, i - last - 1)
                last = i
        return best
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

移动方向可以从右向左。开头与末尾没有两个端点夹住的零段不能计入。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 双指针

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
