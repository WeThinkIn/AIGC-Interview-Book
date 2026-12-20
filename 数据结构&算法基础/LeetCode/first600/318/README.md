# 318. 最大单词长度乘积

中等 · 算法 · [原题](https://leetcode.cn/problems/maximum-product-of-word-lengths/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../317/README.md) · [下一题](../319/README.md)

在一组小写单词中选两个没有共同字母的单词，使长度乘积最大。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/maximum-product-of-word-lengths/submissions/764040562/) | 168/168 | 56 ms | 99.24% | 21.9 MB | 90.84% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 压缩字母集合，按长度上界提前结束

用二十六位掩码表示每个单词用到的字母。相同掩码只保留最长单词，按长度递减枚举两个掩码，按位与为零时更新答案。

### 为什么成立

同掩码单词拥有完全相同的可配对对象，较短者不会更好。长度已经降序，给定第一个掩码时首个不相交对象就是可选的最长搭档。L 为字符总数，d 为不同掩码数。

时间复杂度为 `O(L+d²)`，辅助空间为 `O(d)`。

### 边界条件

长度乘积已经不超过当前答案时，可以跳过后面的更短搭档。单词内部字母重复不会增加掩码的置位数量。

### Python 3

```python
class Solution:
    def maxProduct(self, words):
        sizes = {}
        for word in words:
            bits = 0
            for ch in set(word):
                bits |= 1 << (ord(ch) - 97)
            if len(word) > sizes.get(bits, 0):
                sizes[bits] = len(word)
        items = sorted(((v, k) for k, v in sizes.items()), reverse=True)
        best = 0
        for i, (length, x) in enumerate(items):
            if length * length <= best:
                break
            for j in range(i + 1, len(items)):
                width, y = items[j]
                if length * width <= best:
                    break
                if not x & y:
                    best = length * width
                    break
        return best
```

## C++ 与 Java 的实现细节

把小写字母集合压缩到 26 位。若两个掩码按位与为零，单词就没有公共字母。每次只和之前的单词比较，时间 O(总长度+n²)，空间 O(n)。

### C++

```cpp
class Solution {
public:
    int maxProduct(vector<string>& words) {
        int best = 0;
        vector<int> masks(words.size());
        for (int i = 0; i < words.size(); i++) {
            for (char c : words[i])
                masks[i] |= 1 << (c - 'a');
            for (int j = 0; j < i; j++)
                if (!(masks[i] & masks[j]))
                    best = max(best, (int)(words[i].size() * words[j].size()));
        }
        return best;
    }
};
```

### Java

```java
class Solution {
    public int maxProduct(String[] words) {
        int best = 0;
        int[] masks = new int[words.length];
        for (int i = 0; i < words.length; i++) {
            String s = words[i];
            for (int k = 0; k < s.length(); k++)
                masks[i] |= 1 << (s.charAt(k) - 'a');
            for (int j = 0; j < i; j++)
                if ((masks[i] & masks[j]) == 0)
                    best = Math.max(best, s.length() * words[j].length());
        }
        return best;
    }
}
```

## 本地复核

Python 3 通过 3 + 90 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
