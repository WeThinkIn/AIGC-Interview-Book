# 293. 翻转游戏

简单 · 算法 · [原题](https://leetcode.cn/problems/flip-game/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../292/README.md) · [下一题](../294/README.md)

一次将相邻两个加号改为减号，列出能得到的全部新串。

**会员题，仅完成本地验证。** 本题参考 [Doocs 公开题型说明](https://github.com/doocs/leetcode/blob/a53b868b7e9463b2e78f72ebf819c7c40c70c68b/solution/0200-0299/0293.Flip%20Game/README.md)（CC BY-SA 4.0）核对题意和接口。方法签名依据公开资料整理，仍需与会员编辑器的当前模板核对。源码及补充测试由本书另行实现。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](solution.py) | 会员题 · 仅本地 | — | — | — | — | — |
| [C++](solution.cpp) | 会员题 · 仅本地 | — | — | — | — | — |
| [Java](Solution.java) | 会员题 · 仅本地 | — | — | — | — | — |

</div>

## 枚举可翻转的两个相邻位置

依次检查每个可能的起点，匹配两个加号时拼接左侧、两个减号和右侧。

### 为什么成立

每次变换的起点唯一，不同起点至少有一个被改位置不同，因此枚举不会产生重复结果。

时间复杂度为 `O(n+nR)，R 为结果数`，辅助空间为 `O(n)，不计输出`。

### 边界条件

三个连续加号对应两种不同操作，扫描时不能跨过重叠位置。

### Python 3

```python
class Solution:
    def generatePossibleNextMoves(self, currentState):
        return [
            currentState[:i] + "--" + currentState[i + 2 :]
            for i in range(len(currentState) - 1)
            if currentState.startswith("++", i)
        ]
```

## C++ 与 Java 的实现细节

每次把一对连续加号改成减号，保存快照后恢复原字符。下一次从紧邻位置继续以覆盖重叠选择。若有 K 个结果，时间 O(n(K+1))，除结果外缓冲区 O(n)。

### C++

```cpp
class Solution {
public:
    vector<string> generatePossibleNextMoves(string s) {
        vector<string> out;
        for (int i = 1; i < s.size(); i++)
            if (s[i] == '+' && s[i - 1] == '+') {
                s[i] = s[i - 1] = '-';
                out.push_back(s);
                s[i] = s[i - 1] = '+';
            }
        return out;
    }
};
```

### Java

```java
class Solution {
    public List<String> generatePossibleNextMoves(String currentState) {
        List<String> out = new ArrayList<>();
        char[] a = currentState.toCharArray();
        for (int i = 1; i < a.length; i++)
            if (a[i] == '+' && a[i - 1] == '+') {
                a[i] = a[i - 1] = '-';
                out.add(new String(a));
                a[i] = a[i - 1] = '+';
            }
        return out;
    }
}
```

## 本地复核

Python 3 通过 2047 项断言、C++ 通过 0 + 15 组、Java 通过 0 + 15 组。

会员题只用自拟用例，公开样例计为零。

[复现方法](../复现.md) · [本题证据](verification.json)
