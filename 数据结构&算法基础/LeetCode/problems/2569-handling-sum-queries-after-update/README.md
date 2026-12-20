# 2569. 更新数组后处理求和查询

[力扣中国站原题](https://leetcode.cn/problems/handling-sum-queries-after-update/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2501-2600.md)

对二进制数组执行区间翻转，或按倍数加到另一个数组，按需输出后者的总和。

## 整数位集翻转区间并缓存置位数

第一数组压成一个二进制整数，区间翻转等于与连续一组成的掩码异或。第二数组仅保留总和，遇到加法时按当前置位数计算总增量。

## 为什么成立

每个一对总和恰好贡献一次乘数。只有翻转会使置位数缓存失效，连续加法可复用。整数位运算一次处理多个位，但代价仍取决于位集长度。

## Python 3 实现

```python
class Solution:
    def handleQuery(self, nums1, nums2, queries):
        bits = int(bytes(x + 48 for x in nums1), 2)
        n = len(nums1)
        ans = []
        total = sum(nums2)
        ones = bits.bit_count()
        for op, x, y in queries:
            if op == 1:
                bits ^= ((1 << (y - x + 1)) - 1) << (n - 1 - y)
                ones = None
            elif op == 2:
                if ones is None:
                    ones = bits.bit_count()
                total += x * ones
            else:
                ans.append(total)
        return ans
```

时间为 O(n+q+(f+c)⌈n/w⌉)，f 为翻转次数，c 为重算次数，w 为大整数每个存储块的位数，辅助空间为 O(n)，包含构建位集的字节串，不计答案。

## 边界与验证

首元素对应最高位，掩码需要按固定长度对齐。连续翻转后只在下一次加法时重算置位数。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

线段树 · 数组

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
