# 344. 反转字符串

简单 · 算法 · [原题](https://leetcode.cn/problems/reverse-string/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../343/README.md) · [下一题](../345/README.md)

在原字符数组中颠倒全部字符的顺序。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/reverse-string/submissions/764045394/) | 477/477 | 0 ms | 100.00% | 23.4 MB | 5.04% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 原地交换对称字符

使用列表的原地反转操作，它将首尾对应元素交换并向中间推进。

### 为什么成立

下标 i 与 n−1−i 对应，交换每一对后各字符都到达镜像位置。奇数长度时中心字符留在原位。

时间复杂度为 `O(n)`，辅助空间为 `O(1)`。

### 边界条件

调用会直接修改传入列表，方法无需返回数组。切片得到的反转副本会额外占用线性空间。

### Python 3

```python
class Solution:
    def reverseString(self, s):
        s.reverse()
```

## C++ 与 Java 的实现细节

左右指针交换字符直到相遇，已越过的两端都已就位。时间 O(n)，额外空间 O(1)。

### C++

```cpp
class Solution {
public:
    void reverseString(vector<char>& s) {
        reverse(s.begin(), s.end());
    }
};
```

### Java

```java
class Solution {
    public void reverseString(char[] s) {
        for (int i = 0, j = s.length - 1; i < j; i++, j--) {
            char t = s[i];
            s[i] = s[j];
            s[j] = t;
        }
    }
}
```

## 本地复核

Python 3 通过 2 + 75 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
