# 2379. 得到 K 个黑块的最少涂色次数

[力扣中国站原题](https://leetcode.cn/problems/minimum-recolors-to-get-k-consecutive-black-blocks/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2301-2400.md)

可以把白块涂成黑块，求出现连续 k 个黑块最少要涂多少次。

## 滑动统计长度为 k 的窗口内白块数

先统计首个长度为 k 的窗口中白块的个数，向右滑动时加入新位置并减去移出位置的白块贡献，记录最小值。

## 为什么成立

某段要全部变黑，里面每个白块都必须且只需涂一次。枚举所有长度为 k 的段并比较白块数即可找到最优操作量。

## Python 3 实现

```python
class Solution:
    def minimumRecolors(self, blocks, k):
        count = blocks.count("W", 0, k)
        best = count
        for i in range(k, len(blocks)):
            count += (blocks[i] == "W") - (blocks[i - k] == "W")
            if count < best:
                best = count
        return best
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

已有 k 个连续黑块时答案为零。k 等于总长度时只需检查一次。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

字符串 · 滑动窗口

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
