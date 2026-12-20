# 811. 子域名访问计数

[力扣中国站原题](https://leetcode.cn/problems/subdomain-visit-count/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0801-0900.md)

汇总一组域名访问记录，统计每个完整域名及其所有上级域名的访问次数。

## 以点号为分界累加域名后缀次数

先把访问次数加入完整域名。扫描字符串，每遇到一个点就将其右边的整段后缀也累加同样次数。

## 为什么成立

所有合法上级域名都由去掉若干个完整前缀标签得到，其起点恰好在点号之后。每条记录为每个相应层级贡献一次。题目最多三级，L 为总输入长度。

## Python 3 实现

```python
from collections import Counter


class Solution:
    def subdomainVisits(self, cpdomains):
        counts = Counter()
        for row in cpdomains:
            num, domain = row.split()
            num = int(num)
            counts[domain] += num
            for i, ch in enumerate(domain):
                if ch == ".":
                    counts[domain[i + 1 :]] += num
        return [str(v) + " " + s for s, v in counts.items()]
```

时间为 期望 O(L)，辅助空间为 O(L)。

## 边界与验证

不能对任意字符位置取后缀，也不要漏掉完整域名。不同记录可能共享同一上级，需要累加。

本地通过 2 组公开输入和 46 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 哈希表 · 字符串 · 计数

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
