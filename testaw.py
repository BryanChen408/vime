#!/usr/bin/python
# -*- coding: UTF-8 -*-

from testtool import tool

ROOMS = ('A', 'B', 'C', 'D')
ACS = tuple(room + str(i) for room in ROOMS for i in range(1, 4))
ENTERS = ('enter1', 'enter2', 'enter3')
OPERS = ('oper1', 'oper2', 'oper3')
USERS = ('admin',) + ENTERS + OPERS


def command(name, *args):
    """生成不包含多余空格的接口命令。"""
    def encode(value):
        if isinstance(value, (list, tuple)):
            return '[' + ','.join(str(item) for item in value) + ']'
        return str(value)
    cmd = '{}({})'.format(name, ','.join(encode(a) for a in args))
    result = tool.send_cmd(cmd)
    tool.logger_info('command={} response={!r}'.format(cmd, result))
    return result


def init_service():
    return command('init')


def run_turns(times=1):
    for _ in range(times):
        init_service()


def fields(result):
    """解析成功响应，兼容冒号后的展示空格。"""
    if result == 'E000:Success':
        return []
    prefix = 'E000:Success:'
    if not result.startswith(prefix):
        raise AssertionError('接口返回失败或格式异常：{}'.format(result))
    payload = result[len(prefix):].strip()
    return [item.strip() for item in payload.split('|')] if payload else []


def ac_info(acnum):
    return fields(command('get_ac_info', acnum))


def room_status():
    return fields(command('get_room_status'))


def oper_tasks(oper):
    return fields(command('get_oper_task', oper))


def task_info(task_id):
    return fields(command('get_task_info', task_id))


def inject_fault(acnum):
    # 故障接口仅用于准备数据，不单独验证该接口功能。
    result = fields(command('set_ac_fault', acnum))
    if len(result) != 1 or not result[0]:
        raise AssertionError('无法获取故障工单ID：{}'.format(result))
    return result[0]
