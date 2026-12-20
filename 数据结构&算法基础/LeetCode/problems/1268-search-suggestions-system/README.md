# 1268. 搜索推荐系统

[力扣中国站原题](https://leetcode.cn/problems/search-suggestions-system/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1201-1300.md)

每输入一个字符，给出以当前前缀开头且字典序最小的至多三个商品名称。

## 排序后对逐渐延长的前缀做下界查询

将 P 个商品名排序，对每个查询前缀找第一个不小于它的位置，并检查从该位置开始的三项。新前缀更长，下界可以从旧下界继续。

## 为什么成立

同一前缀的全部词在字典序中形成连续区间，若存在，其第一项就是下界。前面三项以外不可能贡献更靠前的推荐。

## Python 3 实现

```python
from bisect import bisect_left


class Solution:
    def suggestedProducts(self, products, searchWord):
        products.sort()
        ans = []
        i = 0
        prefix = ""
        for c in searchWord:
            prefix += c
            i = bisect_left(products, prefix, i)
            ans.append([w for w in products[i : i + 3] if w.startswith(prefix)])
        return ans
```

时间为 O(P log P·L+q² log(P+1))，辅助空间为 O(P+q)，不含输出。

## 边界与验证

L 为最长商品名长度，q 为查询长度。没有匹配时仍需为后续每个输入字符保留空列表。

本地通过 2 组公开输入和 68 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

字典树 · 数组 · 字符串 · 二分查找

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
