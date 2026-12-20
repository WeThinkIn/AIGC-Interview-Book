# 565. 数组嵌套

中等 · 算法 · [原题](https://leetcode.cn/problems/array-nesting/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../564/README.md) · [下一题](../566/README.md)

求一个下标排列中不断跳转可访问的最多不同元素数。

Python 3 推荐先看[对照解](alternative.py)。时间和内存两项均不低于另一版，至少一项更高。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [基础解](main.py) | [官网通过](https://leetcode.cn/problems/array-nesting/submissions/764148081/) | 885/885 | 96 ms | 18.67% | 30.2 MB | 46.67% |
| [对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/array-nesting/submissions/764161709/) | 885/885 | 33 ms | 100.00% | 30.2 MB | 46.67% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 用可逆的按位取反标记每个环

沿下标跳转，每经过一个数就把它取反变成负数，遇到标记时结束并更新最大长度。扫描完后再对所有值取反恢复。

### 为什么成立

排列的每个点入度和出度均为一，所以图恰好分解成互不相交的环。第一次进入任一环会走遍它的每个位置一次，其后不再重复枚举。

时间复杂度为 `O(n)`，辅助空间为 `O(1)`。

### 边界条件

用取反可以标记零，取负不能。算法会暂时改动数组，返回前完成还原。

### Python 3 · 基础解

```python
class Solution:
    def arrayNesting(self, nums):
        best = 0
        for i in range(len(nums)):
            count = 0
            while nums[i] >= 0:
                nxt = nums[i]
                nums[i] = ~nxt
                i = nxt
                count += 1
            if count > best:
                best = count
        for j, x in enumerate(nums):
            nums[j] = ~x
        return best
```

## 用字节数组标记环，按剩余规模提前结束

利用排列恰由不相交环组成的性质，沿每个未访问位置向前走并标记。记住尚未访问的总数，若已不会产生更长环就提前结束。

每个值只出现一次，未访问节点出发的路径会回到起点。所有剩余环加起来只有剩余节点那么长，因此一旦最大环不短于该总数，就可结束。

时间为 O(n)，辅助空间为 O(n)。额外的访问数组避免改写与恢复输入。自环长度为一，仍要计入答案。

### Python 3 · 对照解

```python
class Solution:
    def arrayNesting(self, nums):
        seen = bytearray(len(nums))
        best = 0
        remaining = len(nums)
        for i, flag in enumerate(seen):
            if flag:
                continue
            k = 0
            while not seen[i]:
                seen[i] = 1
                i = nums[i]
                k += 1
            remaining -= k
            if k > best:
                best = k
            if best >= remaining:
                break
        return best
```

## C++ 与 Java 的实现细节

排列中的每个下标都有唯一的后继和前驱，所以图被拆成互不重叠的环。访问过的值用加 n 标记，最后再恢复原数组。每个下标只走一次，时间 O(n)，辅助空间 O(1)。

### C++

```cpp
class Solution {
public:
    int arrayNesting(vector<int>& nums) {
        int n = nums.size(), ans = 0;
        for (int i = 0; i < n; i++) {
            int j = i, len = 0;
            while (nums[j] < n) {
                int next = nums[j];
                nums[j] += n;
                j = next;
                len++;
            }
            ans = max(ans, len);
        }
        for (int i = 0; i < n; i++)
            nums[i] -= n;
        return ans;
    }
};
```

### Java

```java
class Solution {
    public int arrayNesting(int[] nums) {
        int n = nums.length, ans = 0;
        for (int i = 0; i < n; i++) {
            int j = i, len = 0;
            while (nums[j] < n) {
                int next = nums[j];
                nums[j] += n;
                j = next;
                len++;
            }
            ans = Math.max(ans, len);
        }
        for (int i = 0; i < n; i++)
            nums[i] -= n;
        return ans;
    }
}
```

## 本地复核

基础解 通过 2 + 50 组、对照解 通过 2 + 50 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
