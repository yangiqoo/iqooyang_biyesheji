#ifndef _MYPWM_H_
#define _MYPWM_H_

#include "./SYSTEM/sys/sys.h"
void pwm_gpio_init();
void pwm_init();
void set_pwm_level(uint16_t duty);
void led_control(char command);
#endif