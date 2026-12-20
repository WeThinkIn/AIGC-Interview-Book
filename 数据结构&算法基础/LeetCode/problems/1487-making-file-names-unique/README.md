# 1487. 保证文件名唯一

[力扣中国站原题](https://leetcode.cn/problems/making-file-names-unique/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1401-1500.md)

按输入顺序分配不重复的名称，重名时添加当前最小可用正整数后缀。

## 为每个原名记住下一个可尝试的后缀

同一字典既记录所有实际分配的名字，又记录某个原名上次检查到的后缀位置。重名时从该位置继续探测。

## 为什么成立

已占用的名称不会被释放，跳过的后缀永远不必重新尝试。每次冲突都对应一个已分配的名称，且同一原名的检查指针只前进，故总探测次数为线性级别。

## Python 3 实现

```python
class Solution:
    def getFolderNames(self, names):
        next_id = {}
        out = []
        for s in names:
            candidate = s
            if s in next_id:
                i = next_id[s]
                while f"{s}({i})" in next_id:
                    i += 1
                next_id[s] = i + 1
                candidate = f"{s}({i})"
            next_id[candidate] = 1
            out.append(candidate)
        return out
```

时间为 O(nL) 期望，L 为最长生成名称长度，辅助空间为 O(nL)。

## 边界与验证

输入可能自带括号和数字，完整字符串仍视作独立原名。生成的新名称也必须登记。

本地通过 3 组公开输入和 82 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 哈希表 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
