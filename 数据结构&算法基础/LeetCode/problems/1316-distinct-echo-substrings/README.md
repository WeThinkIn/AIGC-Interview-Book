# 1316. 不同的循环子字符串

[力扣中国站原题](https://leetcode.cn/problems/distinct-echo-substrings/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1301-1400.md)

统计能写成两个相同非空字符串拼接的不同子串数。

## 倍增子串编号精确比较相邻两段

枚举半段长度 h，并维护长度不超过 h 的最大二次幂 w 所对应的子串编号。任一半段由其开头和末尾两个长度 w 的编号唯一描述。

## 为什么成立

因 w≤h<2w，首尾两段覆盖全部字符。两对编号一致当且仅当两个半段完全相同。固定长度时只保存半段编号对即可去重，不同长度的答案必不相同。

## Python 3 实现

```python
class Solution:
    def distinctEchoSubstrings(self, text):
        n = len(text)
        rank = list(text)
        width = 1
        answer = 0
        for half in range(1, n // 2 + 1):
            if half == 2 * width:
                ids = {}
                rank = [
                    ids.setdefault(pair, len(ids)) for pair in zip(rank, rank[width:])
                ]
                width *= 2
            gap = half - width
            seen = set()
            for i in range(n - 2 * half + 1):
                j = i + half
                if rank[i] == rank[j] and rank[i + gap] == rank[j + gap]:
                    seen.add((rank[i], rank[i + gap]))
            answer += len(seen)
        return answer
```

时间为 O(n²) 期望，辅助空间为 O(n)。

## 边界与验证

编号按实际二元组相等性合并，没有滚动哈希的碰撞误判。每个长度都重新建立去重集合。

本地通过 2 组公开输入和 84 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

字典树 · 字符串 · 后缀数组 · Suffix Tree

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
