# 1313. 解压缩编码列表

[力扣中国站原题](https://leetcode.cn/problems/decompress-run-length-encoded-list/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1301-1400.md)

按顺序展开由频次和值组成的编码数组。

## 按频次批量追加

每次读取相邻两项，构造指定数量的同值片段并追加到结果中。

## 为什么成立

处理完前 k 对后，结果恰为它们对应片段的顺序拼接。追加下一段保持此前顺序。

## Python 3 实现

```python
class Solution:
    def decompressRLElist(self, nums):
        out = []
        for i in range(0, len(nums), 2):
            out.extend([nums[i + 1]] * nums[i])
        return out
```

时间为 O(n+L)，L 为解压后长度，辅助空间为 O(f)，f 为最大频次，不含输出。

## 边界与验证

首项是次数，后一项才是需要写入的数值。

本地通过 2 组公开输入和 84 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
