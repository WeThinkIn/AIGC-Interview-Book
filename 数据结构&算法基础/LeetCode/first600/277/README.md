# 277. 搜寻名人

中等 · 算法 · [原题](https://leetcode.cn/problems/find-the-celebrity/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../276/README.md) · [下一题](../278/README.md)

使用两人之间的认识关系接口，寻找被所有其他人认识且不认识任何其他人的人。

**会员题，仅完成本地验证。** 本题参考 [Doocs 公开题型说明](https://github.com/doocs/leetcode/blob/a53b868b7e9463b2e78f72ebf819c7c40c70c68b/solution/0200-0299/0277.Find%20the%20Celebrity/README.md)（CC BY-SA 4.0）核对题意和接口。方法签名依据公开资料整理，仍需与会员编辑器的当前模板核对。源码及补充测试由本书另行实现。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](solution.py) | 会员题 · 仅本地 | — | — | — | — | — |
| [C++](solution.cpp) | 会员题 · 仅本地 | — | — | — | — | — |
| [Java](Solution.java) | 会员题 · 仅本地 | — | — | — | — | — |

</div>

## 一次淘汰候选，再逐人验证

当前候选若认识下一人，淘汰当前候选并换成下一人。若不认识下一人，则下一人不可能是名人。最后逐项验证剩下的候选。

### 为什么成立

每次询问至少排除一人且不会排除真正的名人，所以若存在名人，最后唯一的候选必然是他。复核可以排除无人满足条件的情况。

时间复杂度为 `O(n) 次关系查询`，辅助空间为 `O(1)`。

### 边界条件

不询问自己与自己的关系。knows 由环境提供。

### Python 3

```python
class Solution:
    def findCelebrity(self, n):
        c = 0
        for x in range(1, n):
            if knows(c, x):
                c = x
        for x in range(n):
            if c != x and (knows(c, x) or not knows(x, c)):
                return -1
        return c
```

## C++ 与 Java 的实现细节

一次询问就能排除一个不可能是名人的人。筛选结束后复核唯一候选，编号更大的对象已在筛选时确认不被候选认识，因此省掉重复询问。接口调用 O(n) 次，空间 O(1)。

### C++

```cpp
class Solution {
public:
    int findCelebrity(int n) {
        int c = 0;
        for (int i = 1; i < n; i++)
            if (knows(c, i)) c = i;
        for (int i = 0; i < n; i++)
            if (c != i && ((i < c && knows(c, i)) || !knows(i, c))) return -1;
        return c;
    }
};
```

### Java

```java
public class Solution extends Relation {
    public int findCelebrity(int n) {
        int c = 0;
        for (int i = 1; i < n; i++)
            if (knows(c, i)) c = i;
        for (int i = 0; i < n; i++)
            if (c != i && ((i < c && knows(c, i)) || !knows(i, c))) return -1;
        return c;
    }
}
```

## 本地复核

Python 3 通过 102 项断言、C++ 通过 0 + 6 组、Java 通过 0 + 6 组。

会员题只用自拟用例，公开样例计为零。

[复现方法](../复现.md) · [本题证据](verification.json)
