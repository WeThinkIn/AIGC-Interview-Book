# 1054. 距离相等的条形码

[力扣中国站原题](https://leetcode.cn/problems/distant-barcodes/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1001-1100.md)

将一组条码重新排列，使相邻位置没有相同值，题目保证存在解。

## 把出现最多的条码优先填到偶数下标

统计次数并找出出现最多的值，先填它。其余值按各自的次数连续填充，整个填充顺序为所有偶数下标后接所有奇数下标。

## 为什么成立

第一组的出现次数最多，且不会超过全部偶数位的数量。若后来某组跨越奇偶分界后出现了相邻的同值元素，它至少要填入与偶数位总数一样多的位置。第一组的次数只会更多或相等，此时偶数位已经被第一组占满，与跨界矛盾。u 为不同值数量。

## Python 3 实现

```python
from collections import Counter


class Solution:
    def rearrangeBarcodes(self, barcodes):
        counts = Counter(barcodes)
        most = max(counts, key=counts.get)
        out = [0] * len(barcodes)
        i = 0

        def fill(v, count, i):
            for _ in range(count):
                if i >= len(out):
                    i = 1
                out[i] = v
                i += 2
            return i

        i = fill(most, counts.pop(most), i)
        for v, num in counts.items():
            i = fill(v, num, i)
        return out
```

时间为 期望 O(n)，辅助空间为 O(u) 不计输出。

## 边界与验证

同一个值要集中在同一轮填完。只需找一次最大频数，无需把全部不同值按频率排序。

本地通过 2 组公开输入和 42 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数组 · 哈希表 · 计数

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
