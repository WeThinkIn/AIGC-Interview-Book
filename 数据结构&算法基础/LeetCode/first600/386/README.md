# 386. 字典序排数

中等 · 算法 · [原题](https://leetcode.cn/problems/lexicographical-numbers/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../385/README.md) · [下一题](../387/README.md)

按字典序返回从一到 n 的全部整数。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/lexicographical-numbers/submissions/764046976/) | 27/27 | 11 ms | 77.16% | 22.4 MB | 88.27% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 用整数模拟十进制前缀树的先序后继

优先在当前数字后拼接零，不能下降时就尝试右移到下一个兄弟。若末位已为九或已到上界，就反复去掉末位回到父前缀。

### 为什么成立

按前缀树的先序访问时，某个前缀总先于所有扩展，相同前缀下按下一位从小到大展开。每条树边至多上下各走一次，所以总时间为线性。

时间复杂度为 `O(n)`，辅助空间为 `O(1)，不计输出`。

### 边界条件

不能允许普通加一把末尾的九进位到另一条分支。循环只输出 n 次，无需为最终回退额外保存路径。

### Python 3

```python
class Solution:
    def lexicalOrder(self, n):
        out = []
        x = 1
        for _ in range(n):
            out.append(x)
            if x * 10 <= n:
                x *= 10
            else:
                while x % 10 == 9 or x >= n:
                    x //= 10
                x += 1
        return out
```

## C++ 与 Java 的实现细节

把整数当作十进制前缀树的节点。能补零就先向下走，否则不断去除末位，直到可以进入下一个兄弟。树边只会被往返常数次，时间 O(n)，除输出外空间 O(1)。

### C++

```cpp
class Solution {
public:
    vector<int> lexicalOrder(int n) {
        vector<int> out;
        out.reserve(n);
        int x = 1;
        for (int i = 0; i < n; i++) {
            out.push_back(x);
            if (x <= n / 10)
                x *= 10;
            else {
                while (x % 10 == 9 || x >= n)
                    x /= 10;
                x++;
            }
        }
        return out;
    }
};
```

### Java

```java
class Solution {
    public List<Integer> lexicalOrder(int n) {
        List<Integer> out = new ArrayList<>(n);
        int x = 1;
        for (int i = 0; i < n; i++) {
            out.add(x);
            if (x <= n / 10)
                x *= 10;
            else {
                while (x % 10 == 9 || x >= n)
                    x /= 10;
                x++;
            }
        }
        return out;
    }
}
```

## 本地复核

Python 3 通过 2 + 75 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
