# 2271. 毯子覆盖的最多白色砖块数

[力扣中国站原题](https://leetcode.cn/problems/maximum-white-tiles-covered-by-a-carpet/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2201-2300.md)

白色砖块由互不重叠的闭区间给出，用一条固定长度的地毯最多能覆盖多少块白砖。

## 让地毯右端贴住白色区间末尾

排序后依次让地毯右端与某个区间右端对齐。维护仍和地毯相交的整段白砖数，扣掉最左一段被裁去的长度。

## 为什么成立

若右端在空隙中，向左移动到最近白砖不会损失白砖。若右端在白段内部，向右移到该段末尾时每步新增一块白砖，损失至多一块。故有最优方案以白段末尾为右端。

## Python 3 实现

```python
class Solution:
    def maximumWhiteTiles(self, tiles, carpetLen):
        tiles.sort()
        left = covered = best = 0
        for l, r in tiles:
            if r - l + 1 >= carpetLen:
                return carpetLen
            covered += r - l + 1
            start = r - carpetLen + 1
            while tiles[left][1] < start:
                a, b = tiles[left]
                covered -= b - a + 1
                left += 1
            best = max(best, covered - max(0, start - tiles[left][0]))
        return best
```

时间为 O(n log n)，辅助空间为 O(n)，来自排序。

## 边界与验证

闭区间长度要加一。任意单段长度达到地毯长度时可直接返回理论上限。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数组 · 二分查找 · 前缀和

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
