# 482. 密钥格式化

简单 · 算法 · [原题](https://leetcode.cn/problems/license-key-formatting/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../481/README.md) · [下一题](../483/README.md)

去掉原字符串中的连字符并统一转为大写，从右向左每 k 个字符重新分组。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/license-key-formatting/submissions/764051837/) | 40/40 | 3 ms | 92.31% | 19.4 MB | 89.97% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 用余数确定首组长度

先清理字符并计算总长度除以 k 的余数。余数非零时先切出短首组，余下部分按固定步长取段并用连字符连接。

### 为什么成立

除首组以外必须都是 k 个字符，所以首组的长度由余数唯一决定。余数为零时每组都刚好 k 个字符。

时间复杂度为 `O(n)`，辅助空间为 `O(n)`。

### 边界条件

全为连字符时返回空串。没有短首组时不能额外加入空元素，否则会多出前导连字符。

### Python 3

```python
class Solution:
    def licenseKeyFormatting(self, s, k):
        text = s.replace("-", "").upper()
        head = len(text) % k
        items = [text[:head]] if head else []
        items.extend(text[i : i + k] for i in range(head, len(text), k))
        return "-".join(items)
```

## C++ 与 Java 的实现细节

从右向左跳过旧分隔符，每收到 k 个有效字符，且左侧确有下一个字符时再插入新分隔符。反转结果后只剩首组可以短于 k。时间 O(n)，结果缓冲区 O(n)。

### C++

```cpp
class Solution {
public:
    string licenseKeyFormatting(string s, int k) {
        string out;
        int run = 0;
        for (int i = (int)s.size() - 1; i >= 0; i--) {
            if (s[i] == '-') continue;
            if (run == k) {
                out += '-';
                run = 0;
            }
            out += toupper(s[i]);
            run++;
        }
        reverse(out.begin(), out.end());
        return out;
    }
};
```

### Java

```java
class Solution {
    public String licenseKeyFormatting(String s, int k) {
        StringBuilder out = new StringBuilder();
        int run = 0;
        for (int i = s.length() - 1; i >= 0; i--) {
            if (s.charAt(i) == '-') continue;
            if (run == k) {
                out.append('-');
                run = 0;
            }
            out.append(Character.toUpperCase(s.charAt(i)));
            run++;
        }
        return out.reverse().toString();
    }
}
```

## 本地复核

Python 3 通过 2 + 65 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
