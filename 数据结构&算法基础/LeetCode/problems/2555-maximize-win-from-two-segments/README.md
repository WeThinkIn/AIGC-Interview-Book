# 2555. 两个线段获得的最多奖品

[力扣中国站原题](https://leetcode.cn/problems/maximize-win-from-two-segments/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2501-2600.md)

用两条长度为 k 的闭线段覆盖尽量多的奖品，重合部分只算一次。

## 同步推进左右两条覆盖窗口

固定右侧线段覆盖的最后一件奖品，把左端尽量往前放。每当有奖品离开右侧窗口，就以它为末尾更新左侧能单独覆盖的最大数量。

## 为什么成立

将两线段按右端排序，右段移到以最后一件奖品收尾只会扩大对之前奖品的覆盖。剩余贡献来自右段起点之前，恰由第二个窗口维护的历史最优值给出。

## Python 3 实现

```python
class Solution:
    def maximizeWin(self, prizePositions, k):
        a = prizePositions
        left = start = best = ans = 0
        for right, x in enumerate(a):
            while x - a[left] > k:
                while a[left] - a[start] > k:
                    start += 1
                best = max(best, left - start + 1)
                left += 1
            ans = max(ans, best + right - left + 1)
        return ans
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

长度为零时同一坐标上的奖品仍全部计入。两条线段可以重合。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 二分查找 · 滑动窗口

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
